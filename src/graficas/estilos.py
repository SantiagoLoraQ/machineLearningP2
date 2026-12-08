"""Estilos tipográficos, paletas y utilidades compartidas para gráficas (300 DPI)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import METRICS_DIR, PROJECT_ROOT

FIGURES_DIR: Path = PROJECT_ROOT / "documentacion" / "figuras_overleaf"
SUMMARY_PATH: Path = METRICS_DIR / "empirical_analysis_summary.json"

CLUSTER_COLORS: dict[int, str] = {
    0: "#1b4332",
    1: "#2d6a4f",
    2: "#d97706",
    3: "#0284c7",
}
QUALITY_COLORS: dict[str, str] = {
    "A": "#2d6a4f",
    "B": "#74a988",
    "C": "#d97706",
}


def apply_plot_style() -> None:
    """Aplica la configuración estándar de publicación para todas las figuras."""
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


def save_fig(fig: plt.Figure, filename: str) -> Path:
    """Guarda la figura a 300 DPI en `documentacion/figuras_overleaf` y libera memoria."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / filename
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


apply_plot_style()
