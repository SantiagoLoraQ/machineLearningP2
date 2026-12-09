"""Gestor en segundo plano para ejecutar limpieza y entrenamiento en vivo desde la API."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from src.config import AUDIOS_DIR
from src.entrenamiento.entrenar_no_supervisado import train_unsupervised_pipeline
from src.entrenamiento.entrenar_supervisado import train_model
from src.entrenamiento.evaluar_supervisado import evaluate_model
from src.limpieza.extraer_espectrogramas import extract_all_spectrograms
from src.limpieza.limpiar_dataset import SUPPORTED_AUDIO_EXTENSIONS, clean_manifest


def count_disk_audios() -> dict[str, Any]:
    """Cuenta archivos de audio y carpetas de especies actualmente presentes en `Audios/`."""
    if not AUDIOS_DIR.exists():
        return {"audio_files": 0, "species_folders": 0}

    audio_files = 0
    species_folders = 0
    for entry in AUDIOS_DIR.iterdir():
        if not entry.is_dir():
            continue
        folder_audios = sum(
            1
            for f in entry.rglob("*")
            if f.is_file() and f.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
        )
        if folder_audios > 0:
            species_folders += 1
            audio_files += folder_audios

    return {
        "audio_files": int(audio_files),
        "species_folders": int(species_folders),
    }


class PipelineJobManager:
    """Coordina ejecuciones en vivo del pipeline ML con logs y progreso en tiempo real."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {
            "running": False,
            "status": "idle",  # idle | running | completed | error
            "mode": "full",
            "epochs": 12,
            "current_step": 0,
            "total_steps": 0,
            "step_label": "Listo para ejecutar",
            "progress_pct": 0.0,
            "started_at": None,
            "finished_at": None,
            "start_perf": None,
            "elapsed_sec": 0.0,
            "logs": [],
            "error": "",
            "summary": None,
        }

    def _append_log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            logs = self._state["logs"]
            logs.append(f"[{ts}] {msg}")
            if len(logs) > 250:
                self._state["logs"] = logs[-250:]

    def _update(self, **kwargs: Any) -> None:
        with self._lock:
            self._state.update(kwargs)
            if self._state["running"] and self._state["start_perf"] is not None:
                self._state["elapsed_sec"] = round(
                    time.perf_counter() - float(self._state["start_perf"]), 1
                )

    def get_status(self) -> dict[str, Any]:
        """Devuelve una copia segura del estado actual junto al conteo en disco."""
        disk_audios = count_disk_audios()
        with self._lock:
            elapsed = self._state["elapsed_sec"]
            if self._state["running"] and self._state["start_perf"] is not None:
                elapsed = round(
                    time.perf_counter() - float(self._state["start_perf"]), 1
                )
            return {
                "running": bool(self._state["running"]),
                "status": str(self._state["status"]),
                "mode": str(self._state["mode"]),
                "epochs": int(self._state["epochs"]),
                "current_step": int(self._state["current_step"]),
                "total_steps": int(self._state["total_steps"]),
                "step_label": str(self._state["step_label"]),
                "progress_pct": round(float(self._state["progress_pct"]), 1),
                "started_at": self._state["started_at"],
                "finished_at": self._state["finished_at"],
                "elapsed_sec": elapsed,
                "logs": list(self._state["logs"]),
                "error": str(self._state["error"]),
                "summary": self._state["summary"],
                "disk_audios": disk_audios,
            }

    def start(
        self,
        mode: str,
        epochs: int,
        reload_callback: Callable[[], None],
    ) -> dict[str, Any]:
        """Inicia una ejecución en segundo plano si no hay otra activa."""
        total_steps_map = {
            "full": 5,
            "clean_and_extract": 2,
            "supervised": 2,
            "unsupervised": 1,
        }
        total_steps = total_steps_map.get(mode, 5)

        with self._lock:
            if self._state["running"]:
                raise RuntimeError("Ya existe un entrenamiento en curso.")
            self._state.update(
                {
                    "running": True,
                    "status": "running",
                    "mode": mode,
                    "epochs": int(epochs),
                    "current_step": 0,
                    "total_steps": total_steps,
                    "step_label": "Iniciando pipeline...",
                    "progress_pct": 2.0,
                    "started_at": datetime.now(timezone.utc).isoformat(),
                    "finished_at": None,
                    "start_perf": time.perf_counter(),
                    "elapsed_sec": 0.0,
                    "logs": [],
                    "error": "",
                    "summary": None,
                }
            )

        thread = threading.Thread(
            target=self._run_worker,
            args=(mode, int(epochs), total_steps, reload_callback),
            daemon=True,
        )
        thread.start()
        return self.get_status()

    def _run_worker(
        self,
        mode: str,
        epochs: int,
        total_steps: int,
        reload_callback: Callable[[], None],
    ) -> None:
        summary: dict[str, Any] = {}
        try:
            disk = count_disk_audios()
            self._append_log(
                f"Inicio en modo '{mode}' · Audios detectados en disco: "
                f"{disk['audio_files']} ({disk['species_folders']} especies)."
            )

            step = 0
            if mode in ("full", "clean_and_extract"):
                step += 1
                self._update(
                    current_step=step,
                    step_label="Paso 1: Limpieza y validación física del dataset",
                    progress_pct=round((step - 0.6) * 100.0 / total_steps, 1),
                )
                self._append_log("Ejecutando limpieza sobre manifest_verificado.csv y Audios/...")
                clean_df, audit = clean_manifest()
                summary["clean_records"] = int(len(clean_df))
                summary["num_species"] = int(clean_df["especie"].nunique()) if not clean_df.empty else 0
                self._append_log(
                    f"Limpieza lista: {summary['clean_records']} grabaciones válidas "
                    f"en {summary['num_species']} especies (excluidos: {audit.get('exclusion_summary', {})})."
                )

                step += 1
                self._update(
                    current_step=step,
                    step_label="Paso 2: Extracción de espectrogramas Mel (64×173) y splits",
                    progress_pct=round((step - 0.6) * 100.0 / total_steps, 1),
                )
                self._append_log("Generando ventanas Mel 64×173 y partición estratificada train/val/test...")
                idx_df, spec_errs = extract_all_spectrograms()
                summary["total_windows"] = int(len(idx_df))
                self._append_log(
                    f"Espectrogramas listos: {len(idx_df)} ventanas "
                    f"({idx_df['id'].nunique() if not idx_df.empty else 0} grabaciones, "
                    f"{len(spec_errs)} errores)."
                )

            if mode in ("full", "supervised"):
                step += 1
                base_pct = (step - 1) * 100.0 / total_steps
                span_pct = 100.0 / total_steps
                self._update(
                    current_step=step,
                    step_label=f"Entrenando CNN 2D supervisada ({epochs} épocas máx.)",
                    progress_pct=round(base_pct + 2.0, 1),
                )
                self._append_log(f"Iniciando entrenamiento BirdCNN2D (máx. {epochs} épocas)...")

                def on_epoch(ep: int, total_ep: int, rec: dict[str, Any]) -> None:
                    frac = ep / max(1, total_ep)
                    self._update(
                        step_label=f"Entrenando CNN 2D: época {ep}/{total_ep}",
                        progress_pct=round(base_pct + frac * span_pct, 1),
                    )
                    self._append_log(
                        f"Época {ep:02d}/{total_ep:02d} | "
                        f"train_loss={rec['train_loss']:.4f} | "
                        f"val_loss={rec['val_loss']:.4f} | "
                        f"val_acc={rec['val_accuracy'] * 100:.2f}%"
                    )

                hist = train_model(epochs=epochs, progress_callback=on_epoch)
                self._append_log(
                    f"CNN entrenada: mejor época #{hist['best_epoch']} "
                    f"(val_acc={hist['best_val_accuracy'] * 100:.2f}%)."
                )

                step += 1
                self._update(
                    current_step=step,
                    step_label="Evaluando CNN 2D en conjunto de prueba (Test)",
                    progress_pct=round((step - 0.5) * 100.0 / total_steps, 1),
                )
                self._append_log("Calculando matriz de confusión, reporte por especie y métricas Test...")
                eval_res = evaluate_model()
                tm = eval_res["test_metrics"]
                summary["clean_records"] = summary.get(
                    "clean_records",
                    sum(tm.get("split_counts", {}).values()),
                )
                summary["num_species"] = int(tm["num_classes"])
                summary["test_accuracy_pct"] = round(float(tm["accuracy"]) * 100.0, 2)
                self._append_log(
                    f"Evaluación lista: Test Acc={summary['test_accuracy_pct']}% · "
                    f"Top-5={tm['top5_accuracy'] * 100:.2f}% · F1={tm['f1_macro'] * 100:.2f}%."
                )

            if mode in ("full", "unsupervised"):
                step += 1
                self._update(
                    current_step=step,
                    step_label="Extrayendo 74 rasgos y entrenando Clustering No Supervisado",
                    progress_pct=round((step - 0.5) * 100.0 / total_steps, 1),
                )
                self._append_log("Extrayendo 74 descriptores acústicos y ejecutando PCA + t-SNE + K-Means/Ward/HDBSCAN...")
                ov = train_unsupervised_pipeline(force_extract=True)
                summary["optimal_k"] = int(ov["optimal_k"])
                summary["silhouette"] = ov["primary_metrics"]["silhouette"]
                summary["total_unsupervised_recordings"] = int(ov["total_recordings"])
                self._append_log(
                    f"No supervisado listo: {ov['total_recordings']} grabaciones · "
                    f"K*={ov['optimal_k']} · Silhouette={ov['primary_metrics']['silhouette']}."
                )

            self._append_log("Recargando modelos en el motor de inferencia FastAPI...")
            reload_callback()
            self._append_log("Proceso finalizado con éxito. Interfaz lista para recargar vistas.")

            self._update(
                running=False,
                status="completed",
                current_step=total_steps,
                step_label="Entrenamiento y actualización completados",
                progress_pct=100.0,
                finished_at=datetime.now(timezone.utc).isoformat(),
                summary=summary,
            )
        except Exception as exc:
            self._append_log(f"ERROR: {exc}")
            self._update(
                running=False,
                status="error",
                step_label="Error durante la ejecución",
                finished_at=datetime.now(timezone.utc).isoformat(),
                error=str(exc),
            )
