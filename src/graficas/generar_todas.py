"""Orquestador único para generar las 12 figuras estadísticas (300 DPI).

Uso:
    python -m src.graficas.generar_todas
"""

from __future__ import annotations

import json

from src.config import PROJECT_ROOT
from src.graficas.estilos import FIGURES_DIR, SUMMARY_PATH
from src.graficas.graficas_comparativa import generate_stat12_cross_audit
from src.graficas.graficas_dataset import (
    generate_stat01_and_stat02,
    generate_stat03_and_stat04,
)
from src.graficas.graficas_no_supervisado import generate_unsupervised_stats
from src.graficas.graficas_supervisado import generate_supervised_stats


def main() -> None:
    """Genera todas las figuras estadísticas y guarda el resumen JSON."""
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
