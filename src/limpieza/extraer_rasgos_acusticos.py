"""Extracción de descriptores bioacústicos sin etiquetas (estilo celdas Colab).

Calcula 74 atributos numéricos por grabación a partir de sus espectrogramas
de Mel (64x173 en dB) sin utilizar en ningún momento la etiqueta de especie.

Uso:
    python -m src.limpieza.extraer_rasgos_acusticos
"""

from __future__ import annotations

# %% [SECCIÓN 1] Importaciones y constantes del banco Mel
# Reutiliza las mismas bandas Mel (300 Hz - 11,025 Hz) y duración (4.0 s) del flujo base.
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import dct

from src.config import (
    CLEAN_CSV_PATH,
    CLIP_DURATION_SEC,
    FMAX,
    FMIN,
    N_MELS,
    PROJECT_ROOT,
    SPEC_INDEX_PATH,
    UNSUPERVISED_FEATURES_PATH,
    ensure_directories,
    to_project_relative_posix,
)

# Nombres ordenados de las 74 características acústicas no supervisadas
SUBBAND_NAMES: list[str] = [
    name
    for b in range(16)
    for name in (f"mel_band_{b:02d}_mean", f"mel_band_{b:02d}_std")
]
SPECTRAL_GLOBAL_NAMES: list[str] = [
    "centroid_khz_mean",
    "centroid_khz_std",
    "bandwidth_khz_mean",
    "bandwidth_khz_std",
    "rolloff85_khz_mean",
    "rolloff85_khz_std",
    "flatness_mean",
    "flatness_std",
    "flux_mean",
    "flux_std",
]
MFCC_NAMES: list[str] = [f"mfcc_{i:02d}_mean" for i in range(1, 14)] + [
    f"delta_mfcc_{i:02d}_std" for i in range(1, 14)
]
RHYTHM_NAMES: list[str] = [
    "energy_db_mean",
    "energy_db_std",
    "dynamic_range_db",
    "active_ratio",
    "syllable_rate_hz",
    "temporal_entropy",
]

FEATURE_COLUMNS: list[str] = (
    SUBBAND_NAMES + SPECTRAL_GLOBAL_NAMES + MFCC_NAMES + RHYTHM_NAMES
)


def _mel_center_frequencies_khz(
    n_mels: int = N_MELS, fmin: int = FMIN, fmax: int = FMAX
) -> np.ndarray:
    """Devuelve las frecuencias centrales en kHz de cada una de las 64 bandas Mel."""
    mel_min = 2595.0 * np.log10(1.0 + float(fmin) / 700.0)
    mel_max = 2595.0 * np.log10(1.0 + float(fmax) / 700.0)
    mels = np.linspace(mel_min, mel_max, n_mels + 2)[1:-1]
    hz = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    return (hz / 1000.0).astype(np.float32)


MEL_CENTERS_KHZ = _mel_center_frequencies_khz()


# %% [SECCIÓN 2] Extracción de los 74 descriptores sobre una ventana y por grabación
# Combina sub-bandas Mel, forma espectral, MFCCs y dinámica temporal/rítmica.
def extract_window_features(spec_db: np.ndarray) -> np.ndarray:
    """Extrae el vector de 74 descriptores bioacústicos desde un espectrograma (64, 173)."""
    s_db = np.asarray(spec_db, dtype=np.float32)
    n_mels, n_frames = s_db.shape

    # Potencia relativa lineal para centroides, rolloff y planitud espectral
    power = np.power(10.0, s_db / 10.0, dtype=np.float32)
    frame_power_sum = np.maximum(np.sum(power, axis=0), 1e-10)
    prob = power / frame_power_sum[None, :]

    # 2.1 Sub-bandas Mel (32): 16 grupos de 4 bandas -> media y desviación temporal
    grouped = s_db.reshape(16, n_mels // 16, n_frames).mean(axis=1)
    subband_feats: list[float] = []
    for b in range(16):
        subband_feats.append(float(np.mean(grouped[b])))
        subband_feats.append(float(np.std(grouped[b])))

    # 2.2 Descriptores espectrales globales (10)
    centroid_t = np.sum(MEL_CENTERS_KHZ[:, None] * prob, axis=0)
    bandwidth_t = np.sqrt(
        np.sum(((MEL_CENTERS_KHZ[:, None] - centroid_t[None, :]) ** 2) * prob, axis=0)
    )
    cum_prob = np.cumsum(prob, axis=0)
    rolloff_idx = np.argmax(cum_prob >= 0.85, axis=0)
    rolloff_t = MEL_CENTERS_KHZ[rolloff_idx]

    geo_mean = np.exp(np.mean(np.log(np.maximum(power, 1e-10)), axis=0))
    arith_mean = np.maximum(np.mean(power, axis=0), 1e-10)
    flatness_t = geo_mean / arith_mean

    flux_t = np.sqrt(np.sum(np.diff(prob, axis=1) ** 2, axis=0))

    spectral_feats = [
        float(np.mean(centroid_t)),
        float(np.std(centroid_t)),
        float(np.mean(bandwidth_t)),
        float(np.std(bandwidth_t)),
        float(np.mean(rolloff_t)),
        float(np.std(rolloff_t)),
        float(np.mean(flatness_t)),
        float(np.std(flatness_t)),
        float(np.mean(flux_t)),
        float(np.std(flux_t)),
    ]

    # 2.3 Coeficientes cepstrales MFCC 1..13 y variaciones temporales ΔMFCC (26)
    mfcc_all = dct(s_db, type=2, axis=0, norm="ortho")
    mfcc = mfcc_all[1:14, :]
    delta_mfcc = np.diff(mfcc, axis=1)
    mfcc_feats = [float(v) for v in np.mean(mfcc, axis=1)] + [
        float(v) for v in np.std(delta_mfcc, axis=1)
    ]

    # 2.4 Dinámica temporal y ritmo de pulsos/sílabas (6)
    frame_energy_db = np.mean(s_db, axis=0)
    energy_mean = float(np.mean(frame_energy_db))
    energy_std = float(np.std(frame_energy_db))
    dynamic_range = float(
        np.percentile(frame_energy_db, 95) - np.percentile(frame_energy_db, 10)
    )

    # Suavizado móvil de 3 tramas para estimar eventos vocales activos y tasa silábica
    kernel = np.ones(3, dtype=np.float32) / 3.0
    smoothed_energy = np.convolve(frame_energy_db, kernel, mode="same")
    active_thresh = energy_mean + 0.25 * energy_std
    active_mask = smoothed_energy > active_thresh
    active_ratio = float(np.mean(active_mask))
    onsets = int(np.sum((~active_mask[:-1]) & active_mask[1:]))
    syllable_rate_hz = float(onsets / CLIP_DURATION_SEC)

    t_prob = frame_power_sum / np.maximum(np.sum(frame_power_sum), 1e-10)
    temporal_entropy = float(
        -np.sum(t_prob * np.log(np.maximum(t_prob, 1e-12)))
        / np.log(float(len(t_prob)))
    )

    rhythm_feats = [
        energy_mean,
        energy_std,
        dynamic_range,
        active_ratio,
        syllable_rate_hz,
        temporal_entropy,
    ]

    vec = np.array(
        subband_feats + spectral_feats + mfcc_feats + rhythm_feats, dtype=np.float32
    )
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    return vec


def extract_recording_feature_vector(
    specs_db: list[np.ndarray],
) -> tuple[np.ndarray, list[str]]:
    """Promedia los 74 descriptores entre todas las ventanas de una misma grabación."""
    if not specs_db:
        raise ValueError("La lista de espectrogramas está vacía")
    window_vectors = [extract_window_features(spec) for spec in specs_db]
    mean_vec = np.mean(np.vstack(window_vectors), axis=0).astype(np.float32)
    mean_vec = np.nan_to_num(mean_vec, nan=0.0, posinf=0.0, neginf=0.0)
    return mean_vec, FEATURE_COLUMNS


# %% [SECCIÓN 3] Procesamiento en lote sobre las grabaciones depuradas
# Agrupa ventanas por ID de grabación y guarda data/processed/unsupervised_features.csv.
def extract_all_unsupervised_features(
    spec_index_path: Path = SPEC_INDEX_PATH,
    clean_csv_path: Path = CLEAN_CSV_PATH,
    output_path: Path = UNSUPERVISED_FEATURES_PATH,
) -> pd.DataFrame:
    """Construye la matriz tabular no supervisada (grabaciones x 74 descriptores)."""
    ensure_directories()
    if not spec_index_path.exists():
        raise FileNotFoundError(
            f"No existe {spec_index_path}. Ejecuta primero: python -m src.limpieza.extraer_espectrogramas"
        )

    index_df = pd.read_csv(spec_index_path, dtype={"id": str})
    clean_meta = pd.read_csv(clean_csv_path, dtype={"id": str})[
        ["id", "duracion_seg", "ruta_relativa"]
    ]

    rows: list[dict[str, object]] = []
    grouped = index_df.groupby("id", sort=True)
    total = len(grouped)

    for pos, (rec_id, grp) in enumerate(grouped, start=1):
        specs = [
            np.load(PROJECT_ROOT / Path(rel_p)).astype(np.float32)
            for rel_p in grp["spec_rel_path"].tolist()
        ]
        vec, col_names = extract_recording_feature_vector(specs)
        first = grp.iloc[0]

        # Metadatos solo para auditoría post-hoc (nunca usados al entrenar clustering)
        record: dict[str, object] = {
            "id": str(rec_id),
            "especie": str(first["especie"]),
            "calidad": str(first["calidad"]),
            "tipo_vocalizacion_principal": str(first["tipo_vocalizacion_principal"]),
            "split": str(first["split"]),
            "windows_count": int(len(specs)),
        }
        for col, val in zip(col_names, vec.tolist()):
            record[col] = round(float(val), 6)
        rows.append(record)

        if pos % 250 == 0 or pos == total:
            print(f"Descriptores extraídos: {pos}/{total} grabaciones...")

    feat_df = pd.DataFrame(rows).merge(clean_meta, on="id", how="left")
    feat_df.to_csv(output_path, index=False, encoding="utf-8")
    return feat_df


def main() -> None:
    df = extract_all_unsupervised_features()
    print("=" * 62)
    print("  SECCION DE EXTRACCION DE DESCRIPTORES NO SUPERVISADOS")
    print("=" * 62)
    print(f"  Grabaciones procesadas : {len(df)}")
    print(f"  Descriptores por audio : {len(FEATURE_COLUMNS)}")
    print(f"  Archivo generado       : {to_project_relative_posix(UNSUPERVISED_FEATURES_PATH)}")
    print("=" * 62)


if __name__ == "__main__":
    main()
